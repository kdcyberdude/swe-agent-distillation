"""One bounded balanced capacity request on the original warm actor; no optimizer."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/orchestration'))
import launch_long32k_summary_actor_parent_v2 as actors
import resum32k_combined_probe_v5 as prior


def run(path):
    import httpx
    m = actors.old.load(path)
    out = path.parent
    assert m['id'] == 'WARM5090BALANCED32KCAPACITY3' and m['optimizer_admission'] is False
    actors.old.parent.verify_pins(m['source_sha256'])
    ids = actors.old.load(Path(m['input_token_ids']))
    assert len(ids) == 16384 and prior.output_budget(len(ids), 16384) == 16384
    candidate = {'actor': actors.old.load(actors.PACKET)['actor']}
    before_owner, before = actors.old._selected_snapshot_native(candidate)
    assert before_owner == m['original_actor_owner']
    actors.p.create(out / 'pre_request_selected_witness.json', {'owner': before_owner, 'selected': before})
    deadline = time.monotonic() + 30
    while not (out / 'parent_owned_v1.json').exists() and time.monotonic() < deadline:
        time.sleep(.05)
    own = actors.old.load(out / 'parent_owned_v1.json')
    actual = actors.p.identity(actors.p.Ops(), m['unit'], own['allowed_cmdlines'], invocation=own['invocation_id'])
    assert actual['main_pid'] == os.getpid() == own['main_pid'] and actual['main_start_ticks'] == own['main_start_ticks']
    body = {'model': actors.actor.controls.MODEL, 'prompt': ids, 'n': 1, 'max_tokens': 16384,
            'ignore_eos': True, 'temperature': 1, 'top_p': 1, 'top_k': 0, 'min_p': 0,
            'presence_penalty': 0, 'frequency_penalty': 0, 'repetition_penalty': 1,
            'logprobs': 0, 'seed': 42, 'stream': True,
            'stream_options': {'include_usage': True}, 'return_token_ids': True}
    actors.p.create(out / 'request.json', body)
    started, checked = time.monotonic(), 0
    def observe(count):
        nonlocal checked
        assert time.monotonic() - started < 840
        if time.monotonic() - checked >= 10:
            current = actors.p.identity(actors.p.Ops(), before_owner['unit'], before_owner['allowed_cmdlines'], invocation=before_owner['invocation_id'])
            assert all(current[k] == before_owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group'))
            tmp = out / 'progress.tmp'
            tmp.write_text(json.dumps({'generated_tokens': count, 'elapsed_seconds': time.monotonic()-started})+'\n')
            tmp.replace(out / 'progress.json')
            checked = time.monotonic()
    with httpx.Client(timeout=httpx.Timeout(300, connect=10)) as client:
        with client.stream('POST', 'http://127.0.0.1:8028/v1/completions', json=body) as response:
            actors.p.create(out / 'response_headers.json', {'status': response.status_code, 'headers': dict(response.headers)})
            response.raise_for_status()
            with (out / 'response.sse').open('x') as raw:
                done = []
                def events():
                    for line in response.iter_lines():
                        raw.write(line+'\n'); raw.flush()
                        if line == 'data: [DONE]':
                            done.append(True); break
                        if line.startswith('data: '): yield json.loads(line[6:])
                result = prior.consume(events(), ids, observe)
                assert done == [True]
    after_owner, after = actors.old._selected_snapshot_native(candidate)
    assert after_owner == before_owner and after['workers'] == before['workers']
    actors.p.create(out / 'post_request_selected_witness.json', {'owner': after_owner, 'selected': after})
    actors.p.create(out / 'result.json', {'status': 'actual_warm_actor_balanced32768_capacity_pass',
        **result, 'elapsed_seconds': time.monotonic()-started, 'optimizer_steps': 0,
        'response_sha256': prior.sha(out / 'response.sse'), 'manifest_sha256': prior.sha(path),
        'scope': 'Synthetic forced-length serving capacity only; no quality, behavior-density or training claim.'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest', type=Path, required=True)
    run(ap.parse_args().manifest.resolve())
