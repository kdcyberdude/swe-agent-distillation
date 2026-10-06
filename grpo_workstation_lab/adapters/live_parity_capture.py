"""Capture exact-token, zero-adapter vLLM 0.30 raw-logprob parity cases.

Input cases are predeclared JSON: {"cases": [{"name": ..., "kind": ...,
"prompt_token_ids": [...], "max_tokens": 8, "origin": {...}}]}.
The caller must construct and audit template IDs before this diagnostic.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from server_identity import MODEL, capture as server_capture, proc_identity, sha256

KINDS = {"ordinary", "tool_template", "sliding_gt1024"}
SOURCE_SHA256 = "1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20"


def process_tree(pid: int) -> list[dict]:
    """Record server and descendants, including engine/worker process references."""
    found = {pid}
    while True:
        added = {int(path.parent.name) for path in Path('/proc').glob('[0-9]*/stat')
                 if int(path.read_text().rsplit(') ', 1)[1].split()[1]) in found}
        if added <= found:
            break
        found |= added
    result = []
    for child in sorted(found):
        directory = Path('/proc') / str(child)
        command = (directory / 'cmdline').read_bytes()
        stat = (directory / 'stat').read_text().rsplit(') ', 1)[1].split()
        result.append({"pid": child, "ppid": int(stat[1]), "start_ticks": int(stat[19]),
                       "cmdline_sha256": hashlib.sha256(command).hexdigest()})
    return result


def validate_cases(document: dict) -> list[dict]:
    cases = document.get('cases')
    if not isinstance(cases, list) or len(cases) != 3 or {c.get('kind') for c in cases} != KINDS:
        raise ValueError('Require exactly ordinary, tool_template and sliding_gt1024 cases')
    if len({c.get('name') for c in cases}) != 3:
        raise ValueError('Case names must be unique')
    for case in cases:
        ids = case.get('prompt_token_ids')
        if (not isinstance(ids, list) or len(ids) < 2 or len(ids) > 2048 or
                any(type(x) is not int or x < 0 for x in ids) or
                type(case.get('max_tokens')) is not int or not 1 <= case['max_tokens'] <= 32 or
                not isinstance(case.get('origin'), dict) or not case['origin']):
            raise ValueError('Invalid predeclared exact-token case')
        if case['kind'] == 'sliding_gt1024' and len(ids) <= 1024:
            raise ValueError('Sliding case must cross 1024 tokens')
        if case['kind'] == 'tool_template' and not case['origin'].get('tools'):
            raise ValueError('Tool-template case needs source tools in origin')
    return cases


def parse_response(response: dict, request: dict) -> dict:
    ids = request['prompt']
    if response.get('model') != MODEL or len(response.get('choices', [])) != 1:
        raise ValueError('Wrong server model or choice count')
    choice = response['choices'][0]
    output = choice.get('token_ids')
    if (choice.get('prompt_token_ids') != ids or not isinstance(output, list) or not output or
            len(output) > request['max_tokens'] or any(type(x) is not int or x < 0 for x in output)):
        raise ValueError('Missing or mismatched exact prompt/output IDs')
    logs = (choice.get('logprobs') or {}).get('token_logprobs')
    if not isinstance(logs, list) or len(logs) != len(ids) + len(output):
        raise ValueError('Echoed logprobs do not align with exact IDs')
    if logs[0] is not None or any(type(x) not in (int, float) or not math.isfinite(x) for x in logs[1:]):
        raise ValueError('Missing, nonfinite or unexpected first-token logprob')
    usage = response.get('usage') or {}
    if usage.get('prompt_tokens') != len(ids) or usage.get('completion_tokens') != len(output):
        raise ValueError('Usage token counts differ')
    return {"prompt_token_ids": ids, "output_token_ids": output,
            "selected_prompt_logprobs": logs[:len(ids)],
            "selected_output_logprobs": logs[len(ids):],
            "response_id": response.get('id'), "system_fingerprint": response.get('system_fingerprint'),
            "finish_reason": choice.get('finish_reason'), "usage": usage}


def capture_cases(cases_path: Path, server_config: Path, base_url: str, pid: int) -> dict:
    config = json.loads(server_config.read_text())
    argv = config['argv']
    if argv.count('--logprobs-mode') != 1 or argv[argv.index('--logprobs-mode') + 1] != 'raw_logprobs':
        raise ValueError('New server must explicitly launch --logprobs-mode raw_logprobs')
    if config.get('vllm_version') != '0.30.0' or '--lora-modules' in argv:
        raise ValueError('Require vLLM 0.30.0 and zero adapter')
    cases_bytes = cases_path.read_bytes()
    cases = validate_cases(json.loads(cases_bytes))
    identity = server_capture(server_config=server_config, base_url=base_url, pid=pid,
                              source_sha256=SOURCE_SHA256, policy_version='base')
    site = Path(argv[0]).resolve().parents[1] / 'lib' / f'python{sys.version_info.major}.{sys.version_info.minor}' / 'site-packages'
    source_paths = [Path(argv[0]).resolve(),
                    site / 'vllm/config/model.py',
                    site / 'vllm/entrypoints/openai/completion/protocol.py',
                    site / 'vllm/entrypoints/openai/completion/serving.py']
    source_hashes = {str(path): sha256(path) for path in source_paths}
    before = process_tree(pid)
    captured = []
    for case in cases:
        request = {"model": MODEL, "prompt": case['prompt_token_ids'],
                   "max_tokens": case['max_tokens'], "temperature": 1.0, "top_p": 1.0,
                   "top_k": 0, "min_p": 0.0, "seed": 1901,
                   "watermarking": False,
                   "frequency_penalty": 0.0, "presence_penalty": 0.0,
                   "repetition_penalty": 1.0, "stop": [], "stop_token_ids": [],
                   "ignore_eos": False, "min_tokens": 0, "truncate_prompt_tokens": None,
                   "echo": True, "logprobs": 1,
                   "prompt_logprobs": 1, "add_special_tokens": False,
                   "return_token_ids": True, "return_tokens_as_token_ids": True,
                   "skip_special_tokens": False, "spaces_between_special_tokens": True,
                   "stream": False, "n": 1}
        http = Request(base_url.rstrip('/') + '/completions', json.dumps(request).encode(),
                       {'Content-Type': 'application/json'})
        with urlopen(http, timeout=120) as stream:
            response = json.load(stream)
        captured.append({"name": case['name'], "kind": case['kind'], "origin": case['origin'],
                         "endpoint": "/v1/completions", "request_processing": "integer_ids_no_server_chat_template",
                         "request": request, "selected": parse_response(response, request)})
    after = process_tree(pid)
    if before != after or proc_identity(pid, argv) != identity['process']:
        raise ValueError('Server or worker process identity changed during capture')
    return {"schema_version": 1, "captured_at": datetime.now(timezone.utc).isoformat(),
            "logprobs_mode": "raw_logprobs", "cases_sha256": hashlib.sha256(cases_bytes).hexdigest(),
            "server_identity": identity, "process_tree": before, "server_config_sha256": sha256(server_config),
            "startup_source_hashes": source_hashes,
            "cases": captured, "loaded_bytes_verified": False, "qualified_for_optimizer": False}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--server-config', required=True, type=Path)
    parser.add_argument('--base-url', required=True)
    parser.add_argument('--pid', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = capture_cases(args.cases, args.server_config, args.base_url, args.pid)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(args.output)


if __name__ == '__main__':
    main()
