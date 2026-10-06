"""One current-actor balanced capacity call; reuse the reviewed stream parser."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

import resum32k_combined_probe_v5 as prior
import qatservicev92_witness as witness
from gemma_tiled_kernel_launch_v2 import publish

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/orchestration'))
import qatservicev90_eval_parent_support_v1 as support


def preflight(path):
    manifest = json.loads(path.read_text())
    assert manifest['id'] == 'CURRENTV92BALANCED32K1'
    assert manifest['optimizer_steps'] == 0 and manifest['combined_tokens'] == 32768
    for name, digest in manifest['source_sha256'].items():
        assert prior.sha(ROOT / name) == digest, name
    ids = json.loads(Path(manifest['input_token_ids']).read_text())
    assert len(ids) == 16384 and all(type(i) is int and i >= 0 for i in ids)
    assert prior.output_budget(len(ids), 16384) == 16384
    return manifest, ids


def run(path):
    import httpx
    manifest, ids = preflight(path)
    output = path.parent
    deadline = time.monotonic() + 30
    while not (output / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.1)
    own = json.loads((output / 'parent_owned_v1.json').read_text())
    ops = support.Ops()
    actual = support.identity(ops, manifest['unit'], own['allowed_cmdlines'], invocation=own['invocation_id'])
    assert actual['main_pid'] == os.getpid() == own['main_pid']
    assert actual['main_start_ticks'] == own['main_start_ticks']
    service_owner = json.loads(Path(manifest['service_owner']).read_text())
    def owned():
        actual = support.identity(ops, service_owner['unit'], service_owner['allowed_cmdlines'], invocation=service_owner['invocation_id'])
        assert all(actual[k] == service_owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
    owned()
    live = witness.ServiceWitness(unit=service_owner['unit'], config_path=Path(manifest['server_config']),
        base_url='http://127.0.0.1:8023/v1', expected_gpu_uuids=manifest['service_gpu_uuids'])
    before = live()
    publish(output / 'actual_pre_request_selected_witness.json', {'live': before, 'selected': live.selected})
    body = {'model': 'gemma-4-31b-it-qat-w4a16-ct', 'prompt': ids, 'n': 1,
        'max_tokens': 16384, 'min_tokens': 16384, 'ignore_eos': True, 'temperature': 0,
        'seed': 42, 'stream': True, 'stream_options': {'include_usage': True}, 'return_token_ids': True}
    publish(output / 'request.json', body)
    started, checked = time.monotonic(), 0
    def observe(count):
        nonlocal checked
        assert time.monotonic() - started < 840
        if time.monotonic() - checked >= 10:
            owned()
            tmp = output / 'progress.tmp'
            tmp.write_text(json.dumps({'generated_tokens': count, 'elapsed_seconds': time.monotonic()-started})+'\n')
            tmp.replace(output / 'progress.json')
            checked = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(300, connect=10)) as client:
        with client.stream('POST', 'http://127.0.0.1:8023/v1/completions', json=body) as response:
            publish(output / 'response_headers.json', {'status': response.status_code, 'headers': dict(response.headers)})
            response.raise_for_status()
            with (output / 'response.sse').open('x') as raw:
                done = []
                def events():
                    for line in response.iter_lines():
                        raw.write(line+'\n')
                        raw.flush()
                        if line == 'data: [DONE]':
                            done.append(True)
                            break
                        if line.startswith('data: '):
                            yield json.loads(line[6:])
                result = prior.consume(events(), ids, observe)
                assert done == [True]
    owned()
    after = live()
    assert after == before
    publish(output / 'actual_post_request_selected_witness.json', {'live': after, 'selected': live.selected})
    publish(output / 'result.json', {'status': 'passed_current_v92_actual_balanced32768_capacity', **result,
        'elapsed_seconds': time.monotonic()-started, 'original_service_owner': service_owner,
        'original_caller_owner': own, 'manifest_sha256': prior.sha(path),
        'response_sha256': prior.sha(output / 'response.sse'), 'optimizer_steps': 0,
        'scope': 'One synthetic capacity call on current capture-enabled actor after completed K6 collection; no task-quality or training claim.'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    try:
        run(args.manifest.resolve())
    except Exception as error:
        publish(args.manifest.resolve().parent / 'failure.json', {'error': repr(error)})
        raise
