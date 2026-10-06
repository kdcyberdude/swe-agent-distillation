"""One offline 148-step archived trace replay; raw model scores only."""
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
OUT = LAB / 'experiments/APV3TRACEREPLAY1480'
MANIFEST = OUT / 'manifest.json'
PROMPT_SHA = '73ac79a2029f37039cd84ec4f7296758863979867087e93f0d8d7e93788d926e'
TRACE_SHA = 'f0cd7b077471c9b10ee85aee4c64249f4a4dfbfe5e77d29ffe3541f184e083f5'
FULL_SHA = '8609fe4bb82efeff29b375a0cf3a2699a079310b4908c9f63dfbb8faf64c4fbe'
GAP_THRESHOLD = 0.01
TARGET_ID = 3927
TARGET_POSITION = 1449
SERVER_SCORE = -1.715817928314209
LEARNER_SCORE = -1.517305612564087
ONEGEN_SCORE = -1.5646510124206543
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
    ids = case['prompt']
    trace = case['generated'][:148]
    require(ids_digest(ids) == PROMPT_SHA and ids_digest(trace) == TRACE_SHA and
            ids_digest(ids + trace) == FULL_SHA and trace[-1] == TARGET_ID,
            'original 1302-ID prompt or 148-ID trace differs')
    return ids, trace


def validate_manifest():
    row = json.loads(MANIFEST.read_text())
    require(row['id'] == 'APV3TRACEREPLAY1480' and
            row['input_manifest_sha256'] == replay.INPUT_SHA and
            row['action_capture_sha256'] == replay.ACTION_SHA and
            row['base_sha256'] == replay.BASE_SHA and
            row['original_prefix_ids_sha256'] == PROMPT_SHA and
            row['archived_trace_ids_sha256'] == TRACE_SHA and
            row['prompt_plus_trace_ids_sha256'] == FULL_SHA and
            row['target_position'] == TARGET_POSITION and
            row['prompt_length'] == 1302 and
            row['trace_length'] == 148 and
            row['diagnostic_gap_threshold_nats'] == GAP_THRESHOLD and
            row['target_token_id'] == TARGET_ID and
            row['request_count_max'] == 1 and
            row['vllm_engine']['enable_trace_replay'] is True and
            row['vllm_engine']['enable_lora'] is True and
            row['vllm_engine']['max_lora_rank'] == 32 and
            row['resource_request']['timeout_seconds'] == 900,
            'trace replay manifest differs')
    for name, digest in row['code_sha256'].items():
        require(sha(ROOT / name) == digest, f'pinned source changed: {name}')
    return row


def atomic_new_json(path, row):
    """Publish complete bytes once; readers see absent or fully fsynced JSON."""
    path = Path(path)
    temporary = path.with_name(f'.{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp')
    try:
        with temporary.open('x') as stream:
            json.dump(row, stream, indent=2, sort_keys=True)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)  # Atomic no-overwrite publication.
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


def main_identity():
    stat = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    groups = Path('/proc/self/cgroup').read_text().splitlines()
    return os.getpid(), int(stat[19]), groups


def verified_worker_binding(path, invocation, pid, start, groups, manifest_sha):
    row = json.loads(Path(path).read_text())
    unit = 'grpo-lab-apv3tracereplay1480.service'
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


def response_selected_scores(output, ids, trace):
    require(output.prompt_token_ids == ids, 'vLLM input IDs differ')
    require(len(output.outputs) == 1 and output.outputs[0].token_ids == trace,
            'replayed generated IDs differ from archived trace')
    rows = output.outputs[0].logprobs
    require(rows is not None and len(rows) == len(trace),
            '148 generated-token logprob rows missing')
    scores = []
    for index, token_id in enumerate(trace):
        row = rows[index]
        require(isinstance(row, dict) and token_id in row,
                f'replayed token logprob missing at index {index}')
        value = float(row[token_id].logprob)
        require(math.isfinite(value), f'replayed token logprob nonfinite at index {index}')
        scores.append(value)
    require(TARGET_ID in rows[147], 'target generated-token logprob missing')
    target_score = float(rows[147][TARGET_ID].logprob)
    require(math.isfinite(target_score) and target_score == scores[147],
            'target generated-token logprob nonfinite or differs')
    return target_score, scores


def gap_summary(scores, archived):
    require(len(scores) == len(archived) == 148 and
            all(math.isfinite(float(x)) for x in scores + archived),
            'nonfinite or missing archived/replay scores')
    signed = [float(x) - float(y) for x, y in zip(scores, archived)]
    absolute = [abs(x) for x in signed]
    first = next((i for i, value in enumerate(absolute) if value > GAP_THRESHOLD), None)
    return {'signed_gap_nats_by_index': signed,
            'absolute_gap_nats_by_index': absolute,
            'first_index_above_0p01_nat': first,
            'count_above_0p01_nat': sum(value > GAP_THRESHOLD for value in absolute),
            'mean_absolute_gap_nats': sum(absolute) / 148,
            'max_absolute_gap_nats': max(absolute),
            'target_signed_gap_nats': signed[147]}


def classify(value):
    if abs(value - SERVER_SCORE) <= GAP_THRESHOLD and abs(value - ONEGEN_SCORE) > 0.10:
        return 'near_archive_far_from_onegen_cached_history_supported'
    if abs(value - ONEGEN_SCORE) <= GAP_THRESHOLD and abs(value - SERVER_SCORE) > 0.10:
        return 'near_onegen_far_from_archive_history_insufficient'
    return 'third_or_ambiguous_unresolved'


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
        case = replay.validate_capture()
        ids, trace = frozen_ids(case)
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
                     enable_trace_replay=True, language_model_only=True,
                     logprobs_mode='raw_logprobs')
        require('Using V2 Model Runner' in (OUT / 'unit.log').read_text(),
                'V2 Model Runner not observed in exact unit log')
        pid, ticks, groups = main_identity()
        worker_path = OUT / 'monitor_receipts/workers.json'
        deadline = time.monotonic() + 15
        while not worker_path.exists() and time.monotonic() < deadline:
            time.sleep(0.2)
        workers = verified_worker_binding(worker_path, os.environ['INVOCATION_ID'],
                                          pid, ticks, groups, sha(MANIFEST))
        worker_sha = sha(worker_path)
        phase = 'one_trace_replay_request'
        progress(phase)
        params = SamplingParams(max_tokens=148, logprobs=1,
                                logprob_token_ids=[TARGET_ID],
                                trace_decode_token_ids=trace,
                                temperature=1, top_p=1, top_k=0, min_p=0)
        outputs = engine.generate([{'prompt_token_ids': ids}], params, use_tqdm=False)
        require(len(outputs) == 1, 'one request did not return once')
        score, selected_scores = response_selected_scores(outputs[0], ids, trace)
        cached_tokens = outputs[0].num_cached_tokens
        require(type(cached_tokens) is int and cached_tokens >= 0,
                'prefix-cache token count missing or invalid')
        gaps = gap_summary(selected_scores, case['server_scores'][:148])
        require(sha(worker_path) == worker_sha, 'worker receipt changed during request')
        atomic_new_json(OUT / 'result.json', {
            'schema_version': 1, 'experiment_id': 'APV3TRACEREPLAY1480',
            'status': 'one_archived_trace_replay_diagnostic_complete', 'branch': classify(score),
            'request_count': 1, 'generated_token_count_discarded': 148,
            'forced_trace_not_behavior_sampling': True,
            'v2_model_runner_observed': True, 'trace_replay_enabled': True,
            'optimizer_step': False, 'qualified_for_optimizer': False,
            'manifest_sha256': sha(MANIFEST), 'input_ids_sha256': PROMPT_SHA, 'prompt_length': len(ids),
            'trace_ids_sha256': TRACE_SHA, 'trace_length': len(trace),
            'num_cached_tokens': cached_tokens,
            'prompt_plus_trace_ids_sha256': FULL_SHA,
            'replayed_token_ids': trace, 'replayed_selected_raw_logprobs': selected_scores,
            'replayed_selected_scores_sha256': ids_digest(selected_scores),
            'archived_selected_scores_sha256': ids_digest(case['server_scores'][:148]),
            'gap_threshold_nats': GAP_THRESHOLD, 'gap_summary': gaps,
            'input_manifest_sha256': replay.INPUT_SHA,
            'action_capture_sha256': replay.ACTION_SHA, 'base_sha256': replay.BASE_SHA,
            'target_position': TARGET_POSITION, 'target_token_id': TARGET_ID,
            'api_selected_raw_generated_logprob': score,
            'original_server_raw_logprob': SERVER_SCORE,
            'learner_5090_prefix_raw_logprob': LEARNER_SCORE,
            'onegen1470_raw_logprob': ONEGEN_SCORE,
            'replay_minus_onegen_nats': score - ONEGEN_SCORE,
            'replay_minus_original_server_nats': score - SERVER_SCORE,
            'replay_minus_learner_prefix_nats': score - LEARNER_SCORE,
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
