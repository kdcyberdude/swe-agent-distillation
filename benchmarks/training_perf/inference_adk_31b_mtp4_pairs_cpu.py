"""Paired GPU/CPU/GPU frozen gate, then original native12/120s CPU feedback."""
import argparse
import ast
import inspect
import json
from pathlib import Path
import threading

import inference_adk_31b_mtp4_decode_pairs as pairs
import inference_adk_31b_mtp4_cpu_feedback_history as transport

base = pairs.base
SCREEN = base.screen
EXTENSION = 'inference_31b_mtp4_lanes12_cpu_feedback.TwelveLaneCPUFeedbackWitness'
HANDLER = 'TwelveLaneCPUFeedbackHandler'
PHASES = transport.PHASES


def configure(benchmark,spec,cache):
    pairs.configure(benchmark,spec,cache)
    normalize = benchmark.normalize
    def configured(config,prepared=None):
        value = normalize(config,prepared); args = value['vllm_extra_args']
        index = args.index('--worker-extension-cls')+1
        assert args[index] == base.EXTENSION
        args[index] = EXTENSION
        return value
    benchmark.normalize = configured


def feedback(post,port,enabled):
    reply = post(port,'collective_rpc',dict(method='gemma31b_feedback_mode',kwargs=dict(enabled=enabled),timeout=60))
    rows = reply['results']
    assert len(rows) == 6 and {r['rank'] for r in rows} == set(range(6))
    assert all(r['enabled'] is enabled and r['handler'] == HANDLER and r['pending_cpu_receives'] == 0 for r in rows)
    return rows


class PhasePost:
    def __init__(self,post,directory):
        self.post,self.directory = post,directory
        self.lock,self.phase,self.changes = threading.Lock(),None,[]

    def __call__(self,port,route,payload=None):
        if route == 'v1/completions':
            with self.lock:
                phase = json.loads((self.directory/'request_pipeline_mode.json').read_text())['phase']
                if phase != self.phase:
                    rows = feedback(self.post,port,phase == 'isolated6')
                    self.changes.append(dict(phase=phase,results=rows))
                    (self.directory/'feedback_mode_changes.json').write_text(json.dumps(self.changes,indent=2)+'\n')
                    self.phase = phase
        return self.post(port,route,payload)


def paired_history_screen(post):
    # Clone only this obsolete observer predicate. The request, reply, numerical,
    # timing and power-tail code remains the original frozen screen.
    source = inspect.getsource(base.history.screen)
    before = "len(r['scheduled']) != 1"
    after = "(not 1 <= len(r['scheduled']) <= 2 or (len(r['scheduled']) == 2 and (not isolated or not set(r['scheduled']) <= set(r['pure_decode_request_ids']) or any(not 0 < n <= 5 for n in r['scheduled'].values()))))"
    assert source.count(before) == 1
    changed = source.replace(before,after)
    assert ast.dump(ast.parse(changed.replace(after,before))) == ast.dump(ast.parse(source))
    namespace = base.history.screen.__globals__.copy(); namespace['post'] = post
    exec(compile(changed,inspect.getsourcefile(base.history.screen),'exec'),namespace)
    return namespace['screen']


def screen(selected,config,directory,worker,*,clock,spec):
    phases = PhasePost(base.history.post,directory)
    history_screen,campaign = base.history.screen,base.campaign
    native_protocol = {}
    def cpu_campaign(selected,config,directory,worker,*,clock):
        folder = directory/'native_cpu_feedback'; folder.mkdir()
        before = feedback(phases.post,config['port'],True)
        (folder/'before.json').write_text(json.dumps(before,indent=2)+'\n')
        result = campaign(selected,config,directory,worker,clock=clock)
        after = feedback(phases.post,config['port'],False)
        (folder/'after.json').write_text(json.dumps(after,indent=2)+'\n')
        native_protocol.update(transport.protocol(before,after))
        return result
    base.history.screen,base.campaign = paired_history_screen(phases),cpu_campaign
    try:
        result = SCREEN(selected,config,directory,worker,clock=clock,spec=spec)
    finally:
        base.history.screen,base.campaign = history_screen,campaign
    assert [r['phase'] for r in phases.changes] == ['serial_before','isolated6','serial_after']
    frozen_protocol = transport.protocol(phases.changes[1]['results'],phases.changes[2]['results'])
    steps = [json.loads(line) for line in (directory/'request_pipeline_steps.jsonl').read_text().splitlines()]
    assert all(any(s['phase'] == phase and sorted(s['scheduled'].values()) == [5,5] for s in steps) for phase,_ in PHASES)
    result.update(CPU_transport_protocol=native_protocol,frozen_CPU_transport_protocol=frozen_protocol,
        scope=result['scope']+' Paired native GPU/CPU/GPU frozen gate preserves original18/cross6 '
        'token/text/finish/top5/5e-4 checks; all three frozen phases use six concurrent paired requests. '
        'Only transport changes in middle and current native12/120s. '
        'Actual three-message ordering/consumption on all5receivers required. All12 requests use '
        'unchanged native abort/generation mapping. No full quality,600s or matched whole-job gain.')
    (directory/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def run(args,spec):
    before = base.configure,base.screen,base.history.PHASES
    base.configure,base.screen,base.history.PHASES = configure,screen,PHASES
    try: return base.run(args,spec)
    finally: base.configure,base.screen,base.history.PHASES = before


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--spec',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    run(args,json.loads(args.spec.read_text()))
