"""Nine-response native-only diagnostic; dispatch only through the GPU queue."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys

UUID = 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
ROOT = Path('/home/kd/Desktop/proj/gemma_swe')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value): Path(path).write_text(json.dumps(value, indent=2) + '\n')


def read_spec(path, expected):
    if sha(path) != expected:
        raise ValueError('Frozen spec changed')
    spec = json.loads(Path(path).read_text())
    if spec['schema'] != 'e2b-native-boundary/v31' or spec['uuid'] != UUID or spec['image'] != IMAGE:
        raise ValueError('Original native E2B GPU1 required')
    if spec['responses'] != 9 or spec['timeout_seconds'] != 600:
        raise ValueError('Bounded nine-response diagnostic required')
    for name, value in spec['source_sha256'].items():
        if sha(name) != value:
            raise ValueError('Frozen source/input changed: ' + name)
    if not Path(spec['bundle']).is_relative_to(ART) or not Path(spec['output']).is_relative_to(ART):
        raise ValueError('Private artifacts required')
    from gates import validate_public_input
    validate_public_input(json.loads(Path(spec['input']).read_text()))
    reference = json.loads(Path(spec['reference']).read_text())
    if len(reference['token_ids']) != 335 or reference['finish_reason'] != 'stop':
        raise ValueError('Original unmodified native335 reference required')
    return spec


def command(spec, path, expected):
    output = Path(spec['output'])
    bundle = spec['bundle']
    cmd = ['docker', 'run', '--rm', '--name', spec['container'], '--network', 'none',
        '--gpus', 'device=' + UUID, '--cpus', '8', '--memory', '32g', '--shm-size', '8g']
    env = dict(CUDA_VISIBLE_DEVICES=UUID, E2B_BOUNDARY_ADMITTED=spec['label'],
        PYTHONPATH=bundle, PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1', MAX_JOBS='1', TORCHINDUCTOR_COMPILE_THREADS='1',
        HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', VLLM_ENABLE_V1_MULTIPROCESSING='0',
        ADK_NATIVE_IDENTITY_DIR='/out/generation/identity', E2B_BOUNDARY_INVENTORY=bundle + '/inventory.json')
    for name, value in env.items(): cmd += ['-e', name + '=' + value]
    mounts = [(bundle, bundle, True), (str(output), '/out', False)]
    mounts += [(p, p, True) for p in spec['mounts']]
    for source, target, readonly in mounts:
        cmd += ['--mount', f'type=bind,source={source},target={target}' + (',readonly' if readonly else '')]
    return cmd + ['--entrypoint', '/usr/bin/timeout', IMAGE, '--signal=TERM', '--kill-after=15s',
        '600s', '/usr/bin/python3', bundle + '/run.py', 'worker', '--spec', str(path), '--spec-sha256', expected]


def outer(spec, path, expected):
    jobdir = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / spec['label']
    job = json.loads((jobdir / 'job.json').read_text())
    if job['gpus'] != [1] or job['label'] != spec['label'] or os.environ.get('CUDA_VISIBLE_DEVICES') != UUID or Path(os.environ.get('TMPDIR', '')).resolve() != (jobdir / 'tmp').resolve():
        raise PermissionError('Only the primary bounded GPU queue may dispatch')
    output = Path(spec['output']); output.mkdir(exist_ok=False)
    manifest = json.loads(Path(spec['cache_manifest']).read_text())
    if len(manifest['files']) != 1174 or manifest['image_id'] != IMAGE:
        raise ValueError('Original closed native compiler cache required')
    for row in manifest['files']:
        relative = Path(row['relative'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[0] != 'cache':
            raise ValueError('Invalid native cache relative path')
        source = Path(spec['cache_seed']) / relative
        if source.is_symlink() or sha(source) != row['sha256'] or source.stat().st_size != row['bytes']:
            raise ValueError('Closed native cache changed')
        target = output / 'generation' / relative
        target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(source, target)
    cmd = command(spec, path, expected)
    write(output / 'launch.json', dict(command=cmd, spec_sha256=expected))
    def stop(signum, frame): raise SystemExit(128 + signum)
    previous = signal.signal(signal.SIGTERM, stop)
    try:
        subprocess.run(cmd, timeout=630, check=True)
    finally:
        subprocess.run(['docker', 'rm', '-f', spec['container']], timeout=20, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        signal.signal(signal.SIGTERM, previous)


def worker(spec):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUID or os.environ.get('E2B_BOUNDARY_ADMITTED') != spec['label'] or os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING') != '0':
        raise PermissionError('Exact native GPU1/MP0 queue admission required')
    for path, expected in spec['image_sources'].items():
        if sha(path) != expected: raise ValueError('Pinned image source changed: ' + path)
    out = Path('/out/generation'); (out / 'ipc').mkdir()
    os.environ.update(TMPDIR=str(out / 'ipc'), VLLM_RPC_BASE_PATH=str(out / 'ipc'))
    for key in ('VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR', 'TORCHINDUCTOR_CACHE_DIR', 'FLASHINFER_WORKSPACE_BASE', 'CUDA_CACHE_PATH'):
        os.environ[key] = '/out/generation/cache/' + key
    from dataclasses import asdict
    from gates import compare_native_target
    from vllm import LLM, SamplingParams
    import torch
    data = json.loads(Path(spec['input']).read_text())
    config = copy.deepcopy(data['config'])
    config.update(worker_cls='native_worker.NativeBoundaryWorker', worker_extension_cls='inference_e2b_native_identity.E2BNativeIdentity')
    write(out / 'worker_config.json', config)
    responses = 0
    try:
        llm = LLM(**config)
        identity = llm.collective_rpc('e2b_native_identity')
        if len(identity) != 1 or identity[0]['uuid'] != UUID:
            raise ValueError('Actual worker GPU identity differs')
        write(out / 'identity.json', identity)
        with (out / 'native_controls.jsonl').open('x') as stream:
            for call, group in enumerate([data['requests']] + [[r] for r in data['requests'][:3]], 1):
                if call == 4: llm.collective_rpc('boundary_arm')
                replies = llm.generate([{'prompt_token_ids': r['prompt_token_ids']} for r in group], SamplingParams(temperature=0., max_tokens=512, seed=None, logprobs=None), use_tqdm=False)
                for request, reply in zip(group, replies, strict=True):
                    if len(reply.outputs) != 1: raise ValueError('Original single output required')
                    result = reply.outputs[0]
                    row = dict(call=call, index=request['index'], token_ids=list(result.token_ids), text=result.text, finish_reason=result.finish_reason, stop_reason=result.stop_reason, actual_prompt_token_ids=list(reply.prompt_token_ids), metrics=asdict(reply.metrics))
                    stream.write(json.dumps(row) + '\n'); stream.flush(); responses += 1
                    if row['actual_prompt_token_ids'] != request['prompt_token_ids'] or row['metrics']['is_corrupted'] or row['metrics']['num_preemptions']:
                        raise ValueError('Native input/corruption/preemption mismatch')
                    if call == 4: target = row
        if responses != 9: raise ValueError('Original nine-response prefix required')
        compare_native_target(target, json.loads(Path(spec['reference']).read_text()))
        position = len(target['actual_prompt_token_ids']) + len(target['token_ids']) - 2
        captures = llm.collective_rpc('boundary_take', args=(position, 334))
        if len(captures) != 1 or len(captures[0][0]) != 6:
            raise ValueError('Six actual materialized boundaries required')
        values, bindings = captures[0]
        torch.save(values, out / 'materialized_BF16.pt')
        write(out / 'bindings.json', bindings)
        write(out / 'completion.json', dict(completed=True, native335_exact=True, responses=responses, actual_position=position, replay_count=334, materialized_boundaries=6, Mirage_executed=False, full_numerical_gate=False, scope='Native-only postcompile MLP output observation; fused norm/RoPE inputs unavailable; no model/speed/fullquality promotion'))
    except BaseException as error:
        write(out / 'failure.json', dict(error_type=type(error).__name__, error=str(error), responses=responses, Mirage_executed=False))
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=('outer', 'worker', 'check'))
    parser.add_argument('--spec', type=Path, required=True); parser.add_argument('--spec-sha256', required=True)
    args = parser.parse_args(); spec = read_spec(args.spec, args.spec_sha256)
    if args.mode == 'outer': outer(spec, args.spec, args.spec_sha256)
    elif args.mode == 'worker': worker(spec)
    else: print(json.dumps(dict(passed=True, source_pins=len(spec['source_sha256']), GPU_calls=0)))
