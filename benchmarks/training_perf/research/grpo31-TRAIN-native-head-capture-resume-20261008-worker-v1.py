"""Held PP1 native teacher-force capture of two prescribed retained head rows."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PREPARATION = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-preparation-v1.json'
ACTUAL_PLAN = HERE / 'grpo31-TRAIN-native-head-capture-resume-20261008-admitted-plan-v1.json'


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'w') as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False)
        stream.write('\n')


def selected_case(spec):
    link = spec['retained_attempt0']
    require(sha(link['path']) == link['sha256'], 'Immutable completed original attempt0 changed')
    export = read(link['path'])
    require(export['status'] == 'ARCHIVED_BASE_CASE_CURRENT_EXPORTED'
        and export['attempt_index'] == 0 and export['seed'] == 2026092900
        and export['policy']['version'] == 'base' and export['episode']['status'] == 'complete',
        'Only original completed BASE attempt0 is admitted')
    case = export['calls'][0]['case']
    require(case['episode_segment_index'] == 0 and len(case['generated']) > 0
        and case['action_positions'] == list(range(len(case['prompt']), len(case['prompt']) + len(case['generated'])))
        and len(case['prompt']) + len(case['generated']) <= 32768, 'Original exact first call geometry changed')
    targets = sorted({0, min(127, len(case['generated']) - 1)})
    require(targets == spec['target_action_indices'], 'Prospectively prescribed targets changed')
    return case, targets


def checkpoint(spec):
    link = spec['current_model_identity']
    require(sha(link['path']) == link['sha256'], 'Current full-hash identity receipt changed')
    receipt = read(link['path'])
    path = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
    info = path.stat()
    identity = receipt['current_file_identity']
    require(receipt['status'] == 'pass' and receipt['original_full_hash_matches'] is True
        and receipt['model_modified'] is False and receipt['sha256'] == spec['base_checkpoint_sha256']
        and receipt['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        and Path(receipt['model_path']).resolve() == path.resolve()
        and (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
        == tuple(identity[k] for k in ('device', 'inode', 'size', 'mtime_ns')), 'Current exact BASE identity differs')
    return identity


def admission(path, output):
    path = Path(path).resolve(); output = Path(output).resolve()
    require(path == ACTUAL_PLAN, 'Exact root-admitted capture plan required')
    spec = read(path); held = read(PREPARATION)
    require(set(spec) - set(held) == {'root_source_admission'} and spec['default_off'] is False
        and spec['dispatch_admitted'] is True, 'Explicit root capture admission required')
    for key, value in held.items():
        if key not in ('default_off', 'dispatch_admitted', 'source_sha256'):
            require(spec[key] == value, 'Protected capture field changed: ' + key)
    require(all(spec['source_sha256'].get(k) == v for k, v in held['source_sha256'].items()), 'Source closure omitted')
    review = spec['root_source_admission']
    require(sha(review['path']) == review['sha256'], 'Exact root review pin required')
    job = read(output.parent / 'job.json')
    expected = held['queue_manifest_preparation']
    for key in ('gpus', 'kind', 'diagnostic_timing', 'timeout_seconds', 'cpu_threads', 'max_ram_gib',
                'max_gpu_memory_mib', 'environment', 'command'):
        require(job[key] == expected[key], 'Exact capture queue field differs: ' + key)
    require(job['root_authorized_once'] is True and job['dispatch_allowed'] is True
        and job['source_sha256'] == {**spec['source_sha256'], str(path): sha(path)}, 'Exact queued sources/admission required')
    for name, digest in job['source_sha256'].items():
        require(sha(name) == digest, 'Admitted capture source changed: ' + name)
    inventory = read(ROOT / 'grpo_workstation_lab/inventory/hardware.json')['gpus']
    wanted = {str(ROOT / 'grpo_workstation_lab/orchestration/lease.lock'): fcntl.LOCK_SH,
              str(ROOT / 'grpo_workstation_lab/orchestration/gpu-leases' / (inventory[1]['uuid'] + '.lock')): fcntl.LOCK_EX}
    found = {}
    for fd in Path('/proc/self/fd').iterdir():
        try:
            target = os.readlink(fd)
        except FileNotFoundError:
            continue
        if target in wanted:
            fcntl.flock(int(fd.name), wanted[target] | fcntl.LOCK_NB); found[target] = int(fd.name)
    require(set(found) == set(wanted) and len(os.sched_getaffinity(0)) <= 4, 'Inherited exact GPU1 lease and CPU bound required')
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == spec['gpu_uuid']
        and os.environ.get('OMP_NUM_THREADS') == '2' and os.environ.get('MKL_NUM_THREADS') == '2', 'Exact native capture device/math environment')
    selected_case(spec); checkpoint(spec)
    return spec, {'job_sha256': sha(output.parent / 'job.json'), 'plan_sha256': sha(path), 'inherited_locks': found}


def raw_bytes(tensor, torch):
    return tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()


def write_head(head, output, torch):
    weight = head.weight
    require(type(head.quant_method).__name__ in ('UnquantizedEmbeddingMethod', 'UnquantizedLinearMethod')
        and weight.dtype == torch.bfloat16 and weight.ndim == 2 and weight.shape[0] >= 262144
        and weight.shape[1] == 5376 and head.tp_size == 1, 'Actual unquantized BF16 full head required')
    identity = (weight.data_ptr(), weight._version, tuple(weight.shape), str(weight.dtype))
    path = output / 'effective-native-head-BF16.bin'
    digest = hashlib.sha256()
    with path.open('xb') as stream:
        for start in range(0, 262144, 2048):
            block = raw_bytes(weight[start:start + 2048], torch)
            stream.write(block); digest.update(block)
    require(identity == (weight.data_ptr(), weight._version, tuple(weight.shape), str(weight.dtype)), 'Head changed during passive capture')
    return {'path': str(path), 'sha256': digest.hexdigest(), 'dtype': 'BF16', 'shape': [262144, 5376],
            'bytes': path.stat().st_size, 'quant_method': type(head.quant_method).__name__,
            'capture': 'Actual resident effective head streamed in 2048-row blocks; no reconstructed weights',
            'resident_version': weight._version}


def install():
    import torch
    from safetensors.torch import save_file
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    spec = read(os.environ['GRPO31_NATIVE_HEAD_CAPTURE_PLAN'])
    require(sha(os.environ['GRPO31_NATIVE_HEAD_CAPTURE_PLAN']) == os.environ['GRPO31_NATIVE_HEAD_CAPTURE_PLAN_SHA256'], 'Child plan unchanged')
    for name, digest in spec['source_sha256'].items():
        require(sha(name) == digest, 'Child source changed: ' + name)
    case, targets = selected_case(spec); checkpoint(spec)
    output = Path(os.environ['GRPO31_NATIVE_HEAD_CAPTURE_OUTPUT'])
    original_sample = GPUModelRunner.sample; original_post = GPUModelRunner.postprocess_sampled
    require(not getattr(original_sample, '_grpo31_native_head_capture', False), 'Duplicate capture install')
    seen = set(); pending = {}; head_link = None; native_id = None

    def observed(runner, hidden_states, batch, grammar):
        nonlocal head_link, native_id
        if len(batch.req_ids) != 1:
            return original_sample(runner, hidden_states, batch, grammar)
        slot = int(batch.idx_mapping_np[0])
        prompt = int(runner.req_states.prompt_len.np[slot])
        length = int(runner.req_states.total_len.gpu[slot].item())
        action = length - prompt
        if prompt != len(case['prompt']) or action not in targets or action in seen:
            return original_sample(runner, hidden_states, batch, grammar)
        predictions = batch.positions[batch.logits_indices].tolist()
        if predictions != [length - 1]:
            return original_sample(runner, hidden_states, batch, grammar)  # Native chunked partial prefill.
        prefix = runner.req_states.all_token_ids.gpu[slot, :length].tolist()
        require(prefix == case['prompt'] + case['generated'][:action], 'Actual native retained prefix differs')
        require(runner.is_last_pp_rank and runner.batch_sharder is None and runner.speculator is None
            and grammar is None and batch.num_draft_tokens == 0 and runner.sampler.logprobs_mode == 'raw_logprobs'
            and runner.sampler.trace_replay_state is not None and not bool(runner.sampler.needs_logits_processing[slot])
            and not bool(runner.sampler.penalties_state.use_penalty[slot]), 'Only exact unprocessed native trace head allowed')
        require(predictions == [length - 1] and native_id in (None, batch.req_ids[0]), 'Native prediction/request differs')
        language = getattr(runner.model, 'language_model', runner.model)
        processor = language.logits_processor
        require(processor.soft_cap == 30.0 and processor.scale == 1.0 and processor.head_dtype in (None, torch.bfloat16), 'Native softcap/head math differs')
        if head_link is None:
            head_link = write_head(language.lm_head, output, torch)
        pre = []; post = []; inputs = []
        model = runner.model; compute = model.compute_logits; get_logits = processor._get_logits
        own_compute = 'compute_logits' in model.__dict__; prior_compute = model.__dict__.get('compute_logits')
        own_get = '_get_logits' in processor.__dict__; prior_get = processor.__dict__.get('_get_logits')

        def raw(*args, **kwargs):
            value = get_logits(*args, **kwargs)
            require(args[0].dtype == torch.bfloat16 and tuple(args[0].shape) == (1, 5376)
                and value is not None and tuple(value.shape) == (1, 262144), 'Exact actual head operands required')
            inputs.append(args[0].detach().cpu().clone()); pre.append(value.detach().cpu().clone())
            return value

        def final(*args, **kwargs):
            value = compute(*args, **kwargs)
            post.append(value.detach().cpu().clone())
            return value

        processor._get_logits = raw; model.compute_logits = final
        try:
            result = original_sample(runner, hidden_states, batch, grammar)
        finally:
            if own_compute: model.compute_logits = prior_compute
            else: del model.compute_logits
            if own_get: processor._get_logits = prior_get
            else: del processor._get_logits
        require(len(pre) == len(post) == len(inputs) == 1 and int(result[1][0].item()) == 1
            and int(result[0].sampled_token_ids[0, 0].item()) == case['generated'][action]
            and int(result[0].logprobs_tensors.logprob_token_ids[0, 0].item()) == case['generated'][action], 'Original trace token/count differs')
        path = output / ('action-%03d.safetensors' % action)
        require(not path.exists(), 'Fresh row output required')
        save_file({'hidden_BF16': inputs[0], 'pre_softcap': pre[0], 'post_softcap': post[0]}, str(path))
        pending[slot] = {'kind': 'actual_native_teacher_forced_committed_head_operands_v1', 'action_index': action,
            'selected_token_id': case['generated'][action], 'query_position': length - 1, 'prefix_tokens': length,
            'prefix_sha256': hashlib.sha256(json.dumps(prefix, separators=(',', ':')).encode()).hexdigest(),
            'native_request_id': batch.req_ids[0], 'tensor': {'path': str(path), 'sha256': sha(path)}, 'effective_head': head_link,
            'raw_native_logprob': float(result[0].logprobs_tensors.logprobs[0, 0].item()),
            'source_unchanged': True, 'passive_original_sample_returned': True,
            'forced_trace_not_behavior_sampling': True, 'optimizer_admission': False, 'native_derivative_qualified': False,
            'worker_pid': os.getpid(), 'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
            'worker_cgroup': Path('/proc/self/cgroup').read_text(), 'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}
        seen.add(action); native_id = batch.req_ids[0]
        return result

    def committed(runner, mapping, sampled, counts, rejected, query_start_loc=None):
        result = original_post(runner, mapping, sampled, counts, rejected, query_start_loc)
        for slot in mapping.tolist():
            if slot not in pending:
                continue
            record = pending.pop(slot); length = int(runner.req_states.total_len.gpu[slot].item())
            require(length == record['prefix_tokens'] + 1 and int(runner.req_states.all_token_ids.gpu[slot, length - 1].item()) == record['selected_token_id'], 'Native token not actually committed')
            save(output / ('action-%03d.json' % record['action_index']), {**record, 'actual_committed_token_verified': True})
        return result

    observed._grpo31_native_head_capture = True
    GPUModelRunner.sample = observed; GPUModelRunner.postprocess_sampled = committed


class CaptureExtension:
    """Import installs an optional observer before the original worker is built."""
    pass


def run(path, output):
    started = time.monotonic(); spec, lease = admission(path, output)
    output = Path(output).resolve(); output.mkdir(mode=0o700)
    case, targets = selected_case(spec); before = checkpoint(spec)
    os.environ['GRPO31_NATIVE_HEAD_CAPTURE_PLAN'] = str(ACTUAL_PLAN)
    os.environ['GRPO31_NATIVE_HEAD_CAPTURE_PLAN_SHA256'] = sha(ACTUAL_PLAN)
    os.environ['GRPO31_NATIVE_HEAD_CAPTURE_OUTPUT'] = str(output)
    os.environ['GRPO31_NATIVE_HEAD_CAPTURE_ARMED'] = '1'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    os.environ['PYTHONPATH'] = str(HERE) + os.pathsep + os.environ.get('PYTHONPATH', '')
    sys.path.insert(0, str(HERE))
    signal.alarm(600)
    import torch
    from vllm import LLM, SamplingParams
    device = str(torch.cuda.get_device_properties(0).uuid)
    if not device.startswith('GPU-'): device = 'GPU-' + device
    require(torch.cuda.device_count() == 1 and device == spec['gpu_uuid'], 'Actual physical GPU1 UUID differs')
    llm = None
    try:
        llm = LLM(**spec['native_engine_kwargs'], worker_extension_cls=Path(__file__).stem + '.CaptureExtension')
        params = SamplingParams(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.0, n=1,
            presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, logprobs=0,
            max_tokens=targets[-1] + 1, ignore_eos=True, stop=[], stop_token_ids=[],
            seed=case['seed'], trace_decode_token_ids=case['generated'][:targets[-1] + 1])
        result = llm.generate([{'prompt_token_ids': case['prompt']}], params, use_tqdm=False)
        require(len(result) == 1 and len(result[0].outputs) == 1
            and list(result[0].outputs[0].token_ids) == case['generated'][:targets[-1] + 1], 'Returned exact original retained token sequence differs')
        rows = [read(output / ('action-%03d.json' % index)) for index in targets]
        require(all(row['actual_committed_token_verified'] for row in rows) and before == checkpoint(spec), 'All actual row commits and final BASE identity required')
    finally:
        if llm is not None: llm.llm_engine.engine_core.shutdown()
    # The original engine closes before a small local head VJP uses its captured
    # effective operand. This is an operation diagnostic, never a policy update.
    from safetensors.torch import load_file, save_file
    sys.path.insert(0, str(ROOT / 'benchmarks'))
    from resum_training import selected_logprobs
    head_link = rows[0]['effective_head']
    require(sha(head_link['path']) == head_link['sha256'], 'Captured effective head bytes changed')
    weight = torch.from_file(head_link['path'], shared=False, size=262144 * 5376, dtype=torch.bfloat16).reshape(262144, 5376).to('cuda')
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    for row in rows:
        tensors = load_file(row['tensor']['path'], device='cuda')
        h = tensors['hidden_BF16'].detach().clone().requires_grad_(True)
        ids = torch.tensor([0, row['selected_token_id']], dtype=torch.long, device='cuda')
        positions = torch.tensor([1], dtype=torch.long, device='cuda')
        score = selected_logprobs(h, lambda states: torch.nn.functional.linear(states, weight),
            ids, positions, chunk_size=1, softcap=30.0)
        grad, = torch.autograd.grad(score, h, torch.ones_like(score))
        require(bool(torch.isfinite(score).all()) and bool(torch.isfinite(grad).all()), 'Local selected-head derivative nonfinite')
        candidate = output / ('action-%03d-local-VJP.safetensors' % row['action_index'])
        save_file({'gH_BF16': grad.detach().cpu(), 'selected_logprob_FP32': score.detach().cpu()}, str(candidate))
        row['local_VJP'] = {'path': str(candidate), 'sha256': sha(candidate), 'incoming_selected_logprob_gradient': 1.0,
            'source': str(ROOT / 'benchmarks/resum_training.py'), 'function': 'selected_logprobs',
            'scope': 'Same captured BF16 hidden/effective head; native objective boundary mathematical cast convention only'}
    save(output / 'result.json', {'schema': 'grpo31_native_head_actual_operand_capture_v1', 'status': 'ACTUAL_NATIVE_HEAD_OPERANDS_CAPTURED',
        'rows': rows, 'retained_attempt0': spec['retained_attempt0'], 'queue_lease': lease,
        'wall_seconds': time.monotonic() - started, 'stochastic_rollouts': 0, 'optimizer_steps': 0,
        'native_derivative_qualified': False, 'full_policy_qualified': False, '32768_backward_fit_qualified': False})
    signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path); parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print(json.dumps({'status': 'DEFAULT_OFF', 'GPU_work': False})); return
    require(args.plan is not None and args.output is not None, 'Run requires exact admitted plan and output')
    run(args.plan, args.output)


if __name__ == '__main__':
    main()
elif os.environ.get('GRPO31_NATIVE_HEAD_CAPTURE_ARMED') == '1':
    install()
