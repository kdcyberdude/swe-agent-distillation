"""One offline unforced generated-token raw logprob scalar; no adapter or hook."""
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
OUT = LAB / 'experiments/APV3ONEGEN1470'
MANIFEST = OUT / 'manifest.json'
PROMPT_SHA = 'f8f5ece7d7c44bcebac3e9190af21099a1d20050204901521ca93fca4953b379'
TARGET_ID = 3927
TARGET_POSITION = 1449
SERVER_SCORE = -1.715817928314209
LEARNER_SCORE = -1.517305612564087
GPU_UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
             'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
             'GPU-1738707b-dfa6-96df-839a-a291d4272011')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def frozen_ids(case):
    require(len(case['prompt']) == 1302 and len(case['generated']) == 183 and
            case['generated'][147] == TARGET_ID and
            abs(case['server_scores'][147] - SERVER_SCORE) < 1e-12,
            'frozen captured index 147 differs')
    ids = case['prompt'] + case['generated'][:147]
    require(len(ids) == 1449 and case['generated'][147] == TARGET_ID and
            ids_digest(ids) == PROMPT_SHA, 'original 1449-ID prefix differs')
    return ids


def validate_manifest():
    row = json.loads(MANIFEST.read_text())
    require(row['id'] == 'APV3ONEGEN1470' and
            row['input_manifest_sha256'] == replay.INPUT_SHA and
            row['action_capture_sha256'] == replay.ACTION_SHA and
            row['base_sha256'] == replay.BASE_SHA and
            row['original_prefix_ids_sha256'] == PROMPT_SHA and
            row['target_position'] == TARGET_POSITION and
            row['prompt_length'] == 1449 and
            row['target_token_id'] == TARGET_ID and
            row['request_count_max'] == 1 and
            row['vllm_engine']['enable_lora'] is True and
            row['vllm_engine']['max_lora_rank'] == 32 and
            row['resource_request']['timeout_seconds'] == 900,
            'onegen manifest differs')
    for name, digest in row['code_sha256'].items():
        require(sha(ROOT / name) == digest, f'pinned source changed: {name}')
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


def progress(phase):
    with (OUT / 'progress.jsonl').open('a') as stream:
        stream.write(json.dumps({'phase': phase, 'pid': os.getpid(),
                                 'monotonic_ns': time.monotonic_ns()}) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def main_identity():
    stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    groups = Path('/proc/self/cgroup').read_text().splitlines()
    return os.getpid(), int(stat[19]), groups


def verified_worker_binding(path, invocation, pid, start, groups, manifest_sha):
    row = json.loads(Path(path).read_text())
    unit = 'grpo-lab-apv3onegen1470.service'
    uid = os.getuid()
    cgroup = f'/user.slice/user-{uid}.slice/user@{uid}.service/app.slice/{unit}'
    require(row.get('unit') == unit and row.get('invocation_id') == invocation and
            row.get('main_pid') == pid and row.get('main_start_ticks') == start and
            row.get('cgroup') == cgroup and f'0::{cgroup}' in groups and
            set(row.get('workers', {})) == set(GPU_UUIDS) and
            all(row['workers'][uuid] for uuid in GPU_UUIDS) and
            row.get('command_sha256') == hashlib.sha256(json.dumps(
                json.loads(MANIFEST.read_text())['command'], separators=(',', ':')).encode()).hexdigest() and
            manifest_sha == sha(MANIFEST), 'worker binding missing or foreign')
    return row


def response_selected_score(output, ids):
    require(output.prompt_token_ids == ids, 'vLLM input IDs differ')
    require(len(output.outputs) == 1 and len(output.outputs[0].token_ids) == 1,
            'required one generated token missing')
    generated = output.outputs[0]
    require(generated.logprobs is not None and len(generated.logprobs) == 1,
            'one generated-token logprob row missing')
    row = generated.logprobs[0]
    require(isinstance(row, dict) and TARGET_ID in row,
            'target generated-token logprob missing')
    value = float(row[TARGET_ID].logprob)
    require(math.isfinite(value), 'target generated-token logprob nonfinite')
    return value


def classify(value):
    if abs(value - SERVER_SCORE) <= 0.01:
        return 'near_archived_server_natural_decode'
    if abs(value - LEARNER_SCORE) <= 0.01:
        return 'near_learner_prefix'
    return 'neither_reference_unresolved'


def run():
    phase = 'preflight'
    start_time = time.monotonic()
    try:
        require(os.environ.get('QAT_LAB_GPU_LEASE') == '1' and
                os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID' and
                os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,5' and
                bool(os.environ.get('INVOCATION_ID')), 'exact lease unavailable')
        require(not (OUT / 'result.json').exists() and not (OUT / 'first_error.json').exists(),
                'output receipt already exists')
        manifest = validate_manifest()
        ids = frozen_ids(replay.validate_capture())
        require(sha(BASE / 'model.safetensors') == replay.BASE_SHA,
                'packed QAT base changed')
        phase = 'load_vllm'
        progress(phase)
        from vllm import LLM, SamplingParams
        engine = LLM(model=str(BASE), pipeline_parallel_size=3,
                     tensor_parallel_size=1, max_model_len=65536,
                     gpu_memory_utilization=0.75, max_num_seqs=1,
                     max_num_batched_tokens=2048, enable_prefix_caching=True,
                     enable_lora=True, max_lora_rank=32,
                     language_model_only=True,
                     logprobs_mode='raw_logprobs')
        pid, ticks, groups = main_identity()
        worker_path = OUT / 'monitor_receipts/workers.json'
        deadline = time.monotonic() + 15
        while not worker_path.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        workers = verified_worker_binding(worker_path, os.environ['INVOCATION_ID'],
                                          pid, ticks, groups, sha(MANIFEST))
        worker_sha = sha(worker_path)
        phase = 'one_generation_request'
        progress(phase)
        params = SamplingParams(max_tokens=1, logprobs=1,
                                logprob_token_ids=[TARGET_ID],
                                temperature=1, top_p=1, top_k=0, min_p=0)
        outputs = engine.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)
        require(len(outputs) == 1, 'one request did not return once')
        score = response_selected_score(outputs[0], ids)
        require(sha(worker_path) == worker_sha, 'worker receipt changed during request')
        atomic_new_json(OUT / 'result.json', {
            'schema_version': 1, 'experiment_id': 'APV3ONEGEN1470',
            'status': 'one_unforced_generation_diagnostic_complete', 'branch': classify(score),
            'request_count': 1, 'generated_token_count_discarded': 1,
            'optimizer_step': False, 'qualified_for_optimizer': False,
            'manifest_sha256': sha(MANIFEST), 'input_ids_sha256': PROMPT_SHA, 'prompt_length': len(ids),
            'input_manifest_sha256': replay.INPUT_SHA,
            'action_capture_sha256': replay.ACTION_SHA, 'base_sha256': replay.BASE_SHA,
            'target_position': TARGET_POSITION, 'target_token_id': TARGET_ID,
            'api_selected_raw_generated_logprob': score,
            'sampled_token_id_discarded': int(outputs[0].outputs[0].token_ids[0]),
            'original_server_raw_logprob': SERVER_SCORE,
            'learner_5090_prefix_raw_logprob': LEARNER_SCORE,
            'onegen_minus_original_server_nats': score - SERVER_SCORE,
            'onegen_minus_learner_prefix_nats': score - LEARNER_SCORE,
            'unit': workers['unit'], 'invocation_id': workers['invocation_id'],
            'main_pid': pid, 'main_start_ticks': ticks, 'cgroup': workers['cgroup'],
            'worker_receipt_sha256': worker_sha, 'workers': workers['workers'],
            'elapsed_seconds': time.monotonic() - start_time})
        progress('result_complete')
    except BaseException as error:
        try:
            atomic_new_json(OUT / 'first_error.json', {
                'schema_version': 1, 'phase': phase,
                'error_type': type(error).__name__, 'error_message': str(error)[:512],
                'manifest_sha256': sha(MANIFEST) if MANIFEST.exists() else None})
        finally:
            raise


if __name__ == '__main__':
    if sys.argv[1:]:
        raise SystemExit('No arguments accepted')
    run()
