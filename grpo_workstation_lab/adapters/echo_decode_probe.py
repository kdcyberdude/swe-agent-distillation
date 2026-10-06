"""One live raw-logprob decode versus integer-ID echo diagnostic.

The server is launched and stopped by the orchestrator. This adapter only sends
two bounded requests to an already attested loopback vLLM service.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import Request, urlopen

from live_parity_capture import parse_response
from server_identity import MODEL, capture as source_capture, stable_models_response
from server_worker_identity import compare


CASES_SHA256 = '19d3fd1db3a1b1f45e8ba0a024a119f9f7f901a0402bd323e60492aeba8c7bf6'
CASE_NAME = 'tool_observation_prefix_2048'
FROZEN_Y_ID = 100
SOURCE_SHA256 = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
GPU_UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
             'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
             'GPU-1738707b-dfa6-96df-839a-a291d4272011')


def frozen_prompt(path: Path) -> list[int]:
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CASES_SHA256:
        raise ValueError('Q0S2 frozen case bytes differ')
    matches = [case for case in json.loads(raw)['cases'] if case.get('name') == CASE_NAME]
    if len(matches) != 1:
        raise ValueError('Q0S2 frozen case missing or duplicated')
    ids = matches[0]['prompt_token_ids']
    if (matches[0].get('kind') != 'sliding_gt1024' or len(ids) != 2048 or
            any(type(value) is not int or value < 0 for value in ids)):
        raise ValueError('Q0S2 frozen prompt IDs differ')
    return ids


def completion_request(ids: list[int]) -> dict:
    return {'model': MODEL, 'prompt': ids, 'max_tokens': 1,
            'temperature': 1.0, 'top_p': 1.0, 'top_k': 0, 'min_p': 0.0,
            'seed': 1901, 'watermarking': False,
            'frequency_penalty': 0.0, 'presence_penalty': 0.0,
            'repetition_penalty': 1.0, 'stop': [], 'stop_token_ids': [],
            'ignore_eos': False, 'min_tokens': 0, 'truncate_prompt_tokens': None,
            'echo': True, 'logprobs': 1, 'prompt_logprobs': 1,
            'add_special_tokens': False, 'return_token_ids': True,
            'return_tokens_as_token_ids': True, 'skip_special_tokens': False,
            'spaces_between_special_tokens': True, 'stream': False, 'n': 1}


def compare_scores(prompt_ids: list[int], first: dict, second: dict) -> dict:
    """Check exact IDs and select the same y position in decode and prefill."""
    if first['prompt_token_ids'] != prompt_ids or len(first['output_token_ids']) != 1:
        raise ValueError('First completion IDs differ')
    y = first['output_token_ids'][0]
    if y != FROZEN_Y_ID or second['prompt_token_ids'] != [*prompt_ids, FROZEN_Y_ID]:
        raise ValueError('Generated ID or echoed prompt differs from frozen y=100')
    if len(first['selected_output_logprobs']) != 1 or len(second['selected_prompt_logprobs']) != len(prompt_ids) + 1:
        raise ValueError('Selected score lengths differ')
    decode = first['selected_output_logprobs'][0]
    echo = second['selected_prompt_logprobs'][-1]
    if type(decode) not in (float, int) or type(echo) not in (float, int):
        raise ValueError('Selected score missing')
    return {'sampled_y_id': y, 'decode_logprob': decode, 'echo_prompt_logprob': echo,
            'echo_prompt_position_zero_based': len(prompt_ids),
            'echo_minus_decode_nat': echo - decode,
            'absolute_difference_nat': abs(echo - decode)}


def _write_new(path: Path, data: dict) -> None:
    with path.open('x') as stream:
        json.dump(data, stream, indent=2)
        stream.write('\n')


def _snapshot(name: str, args: argparse.Namespace) -> dict:
    path = args.output_dir / name
    command = [sys.executable, str(Path(__file__).with_name('server_worker_identity.py')),
               'capture', '--server-config', str(args.server_config),
               '--base-url', args.base_url, '--unit', args.unit,
               '--expected-workers', '3', '--output', str(path)]
    for uuid in GPU_UUIDS:
        command.extend(['--expected-gpu-uuid', uuid])
    subprocess.run(command, check=True)
    return json.loads(path.read_text())


def _request(base_url: str, request: dict) -> dict:
    http = Request(base_url.rstrip('/') + '/completions', json.dumps(request).encode(),
                   {'Content-Type': 'application/json'})
    with urlopen(http, timeout=120) as response:
        return json.load(response)


def _source_identity(name: str, args: argparse.Namespace, worker: dict) -> dict:
    record = source_capture(server_config=args.server_config, base_url=args.base_url,
                            pid=worker['main_pid'], source_sha256=SOURCE_SHA256,
                            policy_version='base')
    _write_new(args.output_dir / name, record)
    return record


def compare_source_identity(before: dict, after: dict) -> None:
    for key in ('server_config_sha256', 'server_argv', 'process', 'model_path',
                'source_sha256', 'model_files_sha256', 'chat_template_sha256',
                'vllm_version', 'engine', 'policy_version', 'served_alias'):
        if before.get(key) != after.get(key):
            raise ValueError(f'Server source identity changed: {key}')
    if stable_models_response(before['models_response']) != stable_models_response(after['models_response']):
        raise ValueError('Served model identity changed')


def run(args: argparse.Namespace) -> dict:
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    prompt = frozen_prompt(args.cases)
    args.output_dir.mkdir(parents=True)
    journal = {'schema_version': 1, 'experiment_id': 'Q0ECHO',
               'started_utc': datetime.now(timezone.utc).isoformat(),
               'status': 'started', 'case_name': CASE_NAME,
               'cases_sha256': CASES_SHA256, 'prompt_token_count': len(prompt),
               'qualified_for_optimizer': False, 'loaded_bytes_verified': False}
    before = None
    source_before = None
    try:
        before = _snapshot('worker_before.json', args)
        source_before = _source_identity('source_before.json', args, before)
        request_p = completion_request(prompt)
        _write_new(args.output_dir / 'decode_request.json', request_p)
        response_p = _request(args.base_url, request_p)
        _write_new(args.output_dir / 'decode_response.json', response_p)
        first = parse_response(response_p, request_p)
        if first['output_token_ids'] != [FROZEN_Y_ID]:
            journal['status'] = 'inconclusive_generated_id_changed'
            raise ValueError('Request A did not generate predeclared y=100')
        request_echo = completion_request([*prompt, FROZEN_Y_ID])
        _write_new(args.output_dir / 'echo_request.json', request_echo)
        response_echo = _request(args.base_url, request_echo)
        _write_new(args.output_dir / 'echo_response.json', response_echo)
        second = parse_response(response_echo, request_echo)
        journal['comparison'] = compare_scores(prompt, first, second)
    except Exception as error:
        if journal['status'] != 'inconclusive_generated_id_changed':
            journal['status'] = 'failed_preserved'
        journal['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if before is not None:
            try:
                after = _snapshot('worker_after.json', args)
                journal['worker_comparison'] = compare(before, after)
                _write_new(args.output_dir / 'worker_comparison.json', journal['worker_comparison'])
                if source_before is not None:
                    source_after = _source_identity('source_after.json', args, after)
                    compare_source_identity(source_before, source_after)
                    journal['source_identity_stable'] = True
            except Exception as error:
                journal['status'] = 'inconclusive_identity_changed'
                journal['identity_error'] = f'{type(error).__name__}: {error}'
        if (journal['status'] == 'started' and 'worker_comparison' in journal and
                journal.get('source_identity_stable') is True):
            journal['status'] = 'completed_diagnostic'
        journal['finished_utc'] = datetime.now(timezone.utc).isoformat()
        _write_new(args.output_dir / 'result.json', journal)
    if journal['status'] != 'completed_diagnostic':
        raise ValueError(journal.get('identity_error', 'Probe failed'))
    return journal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--server-config', required=True, type=Path)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--unit', required=True)
    parser.add_argument('--output-dir', required=True, type=Path)
    args = parser.parse_args()
    result = run(args)
    print(json.dumps(result['comparison'], indent=2))


if __name__ == '__main__':
    main()
