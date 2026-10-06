"""One offline vLLM PP3 prefill head check for frozen #5 FIRST index 147.

Requires a separately admitted exact three-5090 lease and reviewed lab-only
sitecustomize hook. Does not serve HTTP, execute tools, or train weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import replay_v3_first as replay
from qat_train import BASE, ROOT

LAB = ROOT / 'grpo_workstation_lab'
OUT = LAB / 'experiments/APV3SERVERHEAD1472'
MANIFEST = OUT / 'manifest.json'
ARMING = OUT / 'arm.json'
PROMPT_SHA = '8609fe4bb82efeff29b375a0cf3a2699a079310b4908c9f63dfbb8faf64c4fbe'
TARGET_ID = 3927
TARGET_POSITION = 1449
QUERY_POSITION = 1448
SERVER_SCORE = -1.715817928314209
LEARNER_5090_PREFIX = -1.517305612564087
SOURCE_NAMES = {
    'grpo_workstation_lab/adapters/apv3_server_head1472.py',
    'grpo_workstation_lab/adapters/apv3_server_head1472_instrument.py',
    'grpo_workstation_lab/adapters/apv3_server_head1472_site/sitecustomize.py',
    'grpo_workstation_lab/adapters/replay_v3_first.py',
    'grpo_workstation_lab/adapters/qat_train.py',
    'grpo_workstation_lab/orchestration/apv3_server_head1472_monitor.py',
    'grpo_workstation_lab/orchestration/stack_monitor.py',
    'grpo_workstation_lab/orchestration/lease_run.py',
    'grpo_workstation_lab/orchestration/sample_resource.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/layers/logits_processor.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/lora/layers/logits_processor.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/prompt_logprob.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/logprob.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/model_runner.py',
    'benchmarks/.venv/lib/python3.12/site-packages/vllm/sampling_params.py',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return replay.file_sha(Path(path))


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def frozen_ids(case):
    require(len(case['prompt']) == 1302 and len(case['generated']) == 183 and
            case['generated'][147] == TARGET_ID and
            abs(case['server_scores'][147] - SERVER_SCORE) < 1e-12,
            'frozen captured index 147 differs')
    ids = case['prompt'] + case['generated'][:148]
    require(len(ids) == 1450 and ids[TARGET_POSITION] == TARGET_ID and
            ids_digest(ids) == PROMPT_SHA, 'original 1450-ID prefix differs')
    return ids


def validate_manifest():
    row = json.loads(MANIFEST.read_text())
    pins = row.get('code_sha256') or {}
    require(row.get('id') == 'APV3SERVERHEAD1472' and
            row.get('input_manifest_sha256') == replay.INPUT_SHA and
            row.get('action_capture_sha256') == replay.ACTION_SHA and
            row.get('base_sha256') == replay.BASE_SHA and
            row.get('original_prefix_ids_sha256') == PROMPT_SHA and
            row.get('query_position') == QUERY_POSITION and
            row.get('target_position') == TARGET_POSITION and
            row.get('target_token_id') == TARGET_ID and
            row.get('request_count_max') == 1 and
            row.get('optimizer_step') is False and
            row.get('qualified_for_optimizer') is False and
            row.get('resource_request', {}).get('timeout_seconds') == 1800 and
            set(pins) == SOURCE_NAMES, 'HEAD147 manifest differs')
    for name, digest in pins.items():
        require(sha(ROOT / name) == digest, f'HEAD147 pinned source changed: {name}')
    return row


def atomic_new_json(path, row):
    with Path(path).open('x') as stream:
        json.dump(row, stream, indent=2, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    directory = os.open(Path(path).parent, os.O_RDONLY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def publish_arming(path, row):
    """Expose no arming file until its complete bytes are durable."""
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(row, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic publish; fails if an arm receipt exists.
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def progress(phase):
    with (OUT / 'progress.jsonl').open('a') as stream:
        stream.write(json.dumps({'phase': phase, 'pid': os.getpid(),
                                 'monotonic_ns': time.monotonic_ns()}) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def check_preflight():
    require(os.environ.get('QAT_LAB_GPU_LEASE') == '1' and
            os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and
            os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,5' and
            os.environ.get('APV3_HEAD1472_INSTRUMENT') == '1' and
            os.environ.get('APV3_HEAD1472_PATCH_ACTIVE') == '1' and
            os.environ.get('APV3_HEAD1472_CAPTURE') == str(OUT / 'head147.json') and
            os.environ.get('APV3_HEAD1472_ARMING') == str(ARMING) and
            bool(os.environ.get('INVOCATION_ID')),
            'reviewed 5090 lease or lab-only hook missing')
    require(not (OUT / 'head147.json').exists() and
            not ARMING.exists() and
            not (OUT / 'result.json').exists() and
            not (OUT / 'first_error.json').exists(),
            'HEAD147 output receipt already exists')
    manifest = validate_manifest()
    case = replay.validate_capture()
    ids = frozen_ids(case)
    require(sha(BASE / 'model.safetensors') == replay.BASE_SHA,
            'packed QAT base changed')
    os.environ['APV3_HEAD1472_MAIN_PID'] = str(os.getpid())
    os.environ['APV3_HEAD1472_MAIN_START_TICKS'] = str(
        int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]))
    os.environ['APV3_HEAD1472_MANIFEST_SHA'] = sha(MANIFEST)
    return manifest, ids


def response_selected_score(output, ids):
    require(output.prompt_token_ids == ids and
            output.prompt_logprobs is not None and
            len(output.prompt_logprobs) == 1450,
            'vLLM prompt output IDs/logprobs differ')
    row = output.prompt_logprobs[TARGET_POSITION]
    require(isinstance(row, dict) and TARGET_ID in row,
            'target prompt logprob missing')
    value = float(row[TARGET_ID].logprob)
    require(math.isfinite(value), 'target prompt logprob nonfinite')
    return value


def run():
    phase = 'preflight'
    start = time.monotonic()
    try:
        manifest, ids = check_preflight()
        phase = 'load_vllm'
        progress(phase)
        from vllm import LLM, SamplingParams
        engine = LLM(model=str(BASE), pipeline_parallel_size=3,
                     tensor_parallel_size=1, max_model_len=65536,
                     gpu_memory_utilization=0.75, max_num_seqs=1,
                     max_num_batched_tokens=2048, enable_prefix_caching=True,
                     enable_lora=True, max_lora_rank=32,
                     language_model_only=True, logprobs_mode='raw_logprobs')
        arm_row = {
            'schema_version': 1, 'status': 'armed_after_llm_return',
            'experiment_id': 'APV3SERVERHEAD1472',
            'prompt_ids_sha256': PROMPT_SHA,
            'manifest_sha256': os.environ['APV3_HEAD1472_MANIFEST_SHA'],
            'main_pid': int(os.environ['APV3_HEAD1472_MAIN_PID']),
            'main_start_ticks': int(os.environ['APV3_HEAD1472_MAIN_START_TICKS']),
            'invocation_id': os.environ['INVOCATION_ID'],
            'request_count_max': 1}
        publish_arming(ARMING, arm_row)
        phase = 'one_prefill_request'
        progress(phase)
        params = SamplingParams(max_tokens=1, prompt_logprobs=1,
                                temperature=1, top_p=1, top_k=0, min_p=0)
        outputs = engine.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)
        require(len(outputs) == 1, 'one request did not return once')
        api_score = response_selected_score(outputs[0], ids)
        phase = 'verify_capture'
        progress(phase)
        receipt_path = OUT / 'head147.json'
        require(receipt_path.exists(), 'worker head capture missing')
        receipt = json.loads(receipt_path.read_text())
        require(json.loads(ARMING.read_text()) == arm_row,
                'arming receipt changed during request')
        require(receipt.get('status') == 'one_prompt_row_captured' and
                receipt.get('prompt_length') == 1450 and
                receipt.get('query_position') == QUERY_POSITION and
                receipt.get('target_position') == TARGET_POSITION and
                receipt.get('target_token_id') == TARGET_ID and
                abs(receipt['vllm_raw_prompt_logprob'] - api_score) <= 1e-6,
                'worker/API selected raw prompt score differs')
        server_delta = api_score - SERVER_SCORE
        learner_delta = api_score - LEARNER_5090_PREFIX
        branch = ('reproduces_original_server_prefill' if abs(server_delta) <= 0.01
                  else 'near_learner_prefix_decode_path_next' if abs(learner_delta) <= 0.01
                  else 'neither_reference_unresolved')
        atomic_new_json(OUT / 'result.json', {
            'schema_version': 1, 'status': 'one_factor_diagnostic_complete',
            'branch': branch, 'request_count': 1, 'generated_token_count_discarded': 1,
            'optimizer_step': False, 'qualified_for_optimizer': False,
            'manifest_sha256': sha(MANIFEST), 'capture_sha256': sha(receipt_path),
            'arming_sha256': sha(ARMING),
            'input_ids_sha256': PROMPT_SHA, 'target_token_id': TARGET_ID,
            'api_selected_raw_prompt_logprob': api_score,
            'original_server_raw_logprob': SERVER_SCORE,
            'learner_5090_prefix_raw_logprob': LEARNER_5090_PREFIX,
            'prefill_minus_original_server_nats': server_delta,
            'prefill_minus_learner_prefix_nats': learner_delta,
            'elapsed_seconds': time.monotonic() - start})
        progress('result_complete')
    except BaseException as error:
        try:
            atomic_new_json(OUT / 'first_error.json', {
                'schema_version': 1, 'phase': phase,
                'error_type': type(error).__name__,
                'error_message': str(error)[:2048],
                'manifest_sha256': sha(MANIFEST) if MANIFEST.exists() else None})
        finally:
            raise


if __name__ == '__main__':
    if sys.argv[1:]:
        raise SystemExit('No arguments accepted')
    run()
